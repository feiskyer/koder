"""Prefix-invariance comparison over captured provider request bodies.

Design section 8: strip cache markers, split each request into tools,
system/instructions, wire settings and input, then require every request of a
lane to continue the previous one byte for byte (design 0.7). Values compare
as JSON in the key order sent: providers render tool schemas, Anthropic
``tool_use.input`` and structured-output schemas as sent, so reordering their
keys breaks the cache. Two exceptions follow how providers cache, not bytes:

* A marker needs a part to attach to, so attaching one turns string content
  into a text part. A text part that carried a marker therefore equals string
  content with its text, and the same part unmarked in any key order. Without
  a marker, a flip between string content and a text part is a divergence.
* Anthropic caches by content block and LiteLLM renders consecutive messages
  of one role as one message, so there the previous request's last message may
  gain trailing blocks (a user message appended after a trailing user message).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

CACHE_MARKER_KEYS = frozenset({"cache_control", "prompt_cache_breakpoint"})

# Reasons, in the order they are checked (the order providers render a prompt).
WIRE_CHANGED = "wire_changed"
TOOLS_CHANGED = "tools_changed"
SYSTEM_CHANGED = "system_changed"
SETTINGS_CHANGED = "settings_changed"
INPUT_CHANGED = "input_changed"

_TEXT_PART = {"responses": "input_text", "chat": "text", "anthropic": "text"}


def _is_breakpoint(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == "prompt_cache_breakpoint"


def strip_cache_markers(value: Any) -> Any:
    """Copy ``value`` without cache marker keys or standalone breakpoint entries.

    Marker keys are matched by name at any depth, which assumes no tool schema
    or tool argument uses these names for its own fields.
    """
    if isinstance(value, dict):
        return {k: strip_cache_markers(v) for k, v in value.items() if k not in CACHE_MARKER_KEYS}
    if isinstance(value, list):
        return [strip_cache_markers(item) for item in value if not _is_breakpoint(item)]
    return value


class _MarkedText(dict):
    """A text part that carried a cache marker, stripped of it; see :func:`_same`."""


def _as_parts(wire: str, role: str | None, content: Any) -> Any:
    """Content as a list of parts, stripped of cache markers.

    String content is the list of that one string. A text part keeps its form
    and key order unless it carried a marker, which makes it a
    :class:`_MarkedText`: a part built only to carry a marker may order its
    keys either way (openai types dump text first, LiteLLM builds type first).
    """
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return strip_cache_markers(content)
    text_type = "output_text" if wire == "responses" and role == "assistant" else _TEXT_PART[wire]
    parts = []
    for part in content:
        if _is_breakpoint(part):
            continue
        stripped = strip_cache_markers(part)
        if (
            isinstance(part, dict)
            and not CACHE_MARKER_KEYS.isdisjoint(part)
            and stripped.keys() == {"type", "text"}
            and stripped["type"] == text_type
        ):
            stripped = _MarkedText(stripped)
        parts.append(stripped)
    return parts


def _message(wire: str, item: Any) -> Any:
    if not isinstance(item, dict) or "content" not in item:
        return strip_cache_markers(item)
    message = strip_cache_markers({**item, "content": None})
    message["content"] = _as_parts(wire, item.get("role"), item["content"])
    return message


def _messages(wire: str, items: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(_message(wire, item) for item in items if not _is_breakpoint(item))


@dataclass(frozen=True)
class RequestView:
    """The cache-relevant projection of one request body."""

    wire: str
    tools: tuple[Any, ...]
    system: tuple[Any, ...]
    settings: dict[str, Any]
    input: tuple[Any, ...]


def request_view(wire: str, body: dict[str, Any]) -> RequestView:
    """Split a ``responses``, ``chat`` or ``anthropic`` body, stripping cache markers."""
    tools = tuple(strip_cache_markers(body.get("tools") or []))
    if wire == "responses":
        instructions = body.get("instructions")
        if isinstance(instructions, list):
            system = _messages(wire, instructions)
        else:
            system = (instructions,) if instructions else ()
        items = body.get("input")
        if isinstance(items, str):
            # The SDK's own list form (ItemHelpers.input_to_new_input_list).
            items = [{"content": items, "role": "user"}]
        conversation = _messages(wire, items or ())
        owned = {"tools", "instructions", "input"}
    elif wire == "chat":
        messages = _messages(wire, body.get("messages") or ())
        split = 0
        while split < len(messages) and messages[split].get("role") in {"system", "developer"}:
            split += 1
        system, conversation = messages[:split], messages[split:]
        owned = {"tools", "messages"}
    elif wire == "anthropic":
        system = tuple(_as_parts(wire, None, body.get("system") or []))
        conversation = _messages(wire, body.get("messages") or ())
        owned = {"tools", "system", "messages"}
    else:
        raise ValueError(f"unsupported wire format: {wire}")
    settings = {
        key: strip_cache_markers(value)
        for key, value in body.items()
        if key not in owned and key not in CACHE_MARKER_KEYS
    }
    return RequestView(wire, tools, system, settings, conversation)


def _json(value: Any) -> str:
    """Serialize in the key order sent; see the module docstring."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _same(before: Any, after: Any) -> bool:
    """Whether two view values are equal as sent.

    A :class:`_MarkedText` also equals string content with its text, and the
    same text part unmarked in any key order.
    """
    if _json(before) == _json(after):
        return True
    if isinstance(before, _MarkedText) or isinstance(after, _MarkedText):
        marked, other = (before, after) if isinstance(before, _MarkedText) else (after, before)
        return other == marked["text"] if isinstance(other, str) else other == marked
    if isinstance(before, dict) and isinstance(after, dict):
        return list(before) == list(after) and all(_same(before[k], after[k]) for k in before)
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(map(_same, before, after))
    return False


def _first_difference(previous: Sequence[Any], current: Sequence[Any]) -> int | None:
    for index, (before, after) in enumerate(zip(previous, current, strict=False)):
        if not _same(before, after):
            return index
    if len(previous) != len(current):
        return min(len(previous), len(current))
    return None


def _at(values: Sequence[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


def _grows_last_message(previous: RequestView, current: RequestView, index: int) -> bool:
    """Whether ``index`` is Anthropic's last previous message gaining trailing blocks."""
    if previous.wire != "anthropic" or index != len(previous.input) - 1:
        return False
    before, after = previous.input[index], _at(current.input, index)
    if not (isinstance(before, dict) and isinstance(after, dict)):
        return False
    blocks, grown = before.get("content"), after.get("content")
    return (
        isinstance(blocks, list)
        and isinstance(grown, list)
        and len(grown) > len(blocks)
        and _same({**before, "content": None}, {**after, "content": None})
        and _same(blocks, grown[: len(blocks)])
    )


@dataclass(frozen=True)
class Divergence:
    """First point where a request stops continuing its predecessor.

    ``index`` is the position of the first differing tool, system block or input
    item (``None`` for wire and settings changes); ``previous``/``current`` hold
    the differing values, ``None`` where one side has no entry at ``index``.
    """

    reason: str
    index: int | None
    previous: Any = None
    current: Any = None

    def describe(self, context: int = 240) -> str:
        """Locate the first differing character of the two serialized values."""
        before, after = _json(self.previous), _json(self.current)
        offset = next(
            (i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b),
            min(len(before), len(after)),
        )
        start = max(0, offset - context // 3)
        where = "" if self.index is None else f" at index {self.index}"
        return (
            f"{self.reason}{where}; serialized lengths {len(before)} -> {len(after)}, "
            f"first difference at character {offset}\n"
            f"  previous: {before[start : offset + context]!r}\n"
            f"  current:  {after[start : offset + context]!r}"
        )


def first_divergence(
    previous: RequestView,
    current: RequestView,
    *,
    ignore_settings: Iterable[str] = (),
) -> Divergence | None:
    """Return why ``current`` does not continue ``previous``, or ``None``.

    Tools, system and settings must be identical; the input must start with
    every item of ``previous.input`` (on Anthropic its last message may gain
    trailing blocks; see the module docstring). ``ignore_settings`` names wire
    settings a lane may legitimately vary (a side job's ``max_tokens``).
    """
    if previous.wire != current.wire:
        return Divergence(WIRE_CHANGED, None, previous.wire, current.wire)
    index = _first_difference(previous.tools, current.tools)
    if index is not None:
        return Divergence(
            TOOLS_CHANGED, index, _at(previous.tools, index), _at(current.tools, index)
        )
    index = _first_difference(previous.system, current.system)
    if index is not None:
        return Divergence(
            SYSTEM_CHANGED, index, _at(previous.system, index), _at(current.system, index)
        )
    ignored = set(ignore_settings)
    keys = sorted(
        key
        for key in previous.settings.keys() | current.settings.keys()
        if key not in ignored
        and _json(previous.settings.get(key)) != _json(current.settings.get(key))
    )
    if keys:
        return Divergence(
            SETTINGS_CHANGED,
            None,
            {key: previous.settings.get(key) for key in keys},
            {key: current.settings.get(key) for key in keys},
        )
    index = _first_difference(previous.input, current.input[: len(previous.input)])
    if index is not None and not _grows_last_message(previous, current, index):
        return Divergence(
            INPUT_CHANGED, index, _at(previous.input, index), _at(current.input, index)
        )
    return None


class PrefixInvarianceError(AssertionError):
    """A lane request did not continue its predecessor; ``divergence`` says where."""

    def __init__(self, message: str, *, position: int, divergence: Divergence) -> None:
        super().__init__(message)
        self.position = position
        self.divergence = divergence


def assert_prefix_chain(
    views: Sequence[RequestView],
    *,
    labels: Sequence[str] | None = None,
    ignore_settings: Iterable[str] = (),
) -> None:
    """Raise :class:`PrefixInvarianceError` at the first adjacent pair that breaks the prefix."""
    ignored = tuple(ignore_settings)
    for position in range(1, len(views)):
        divergence = first_divergence(views[position - 1], views[position], ignore_settings=ignored)
        if divergence is not None:
            before = labels[position - 1] if labels else f"request {position - 1}"
            after = labels[position] if labels else f"request {position}"
            raise PrefixInvarianceError(
                f"{after} does not continue {before}: {divergence.describe()}",
                position=position,
                divergence=divergence,
            )


def default_lane(request: Any) -> str:
    """One owner per scenario: tool-bearing requests are ``main``, the rest ``auxiliary``.

    Side jobs and child agents (design 7.2.1, 7.3) also carry tools; scenarios
    with them pass :func:`lanes` a key that tells owners and lanes apart.
    """
    return "main" if request.body.get("tools") else "auxiliary"


def lanes(requests: Iterable[Any], key: Callable[[Any], str] = default_lane) -> dict[str, list]:
    """Group captured requests by lane, keeping arrival order."""
    grouped: dict[str, list] = {}
    for request in requests:
        grouped.setdefault(key(request), []).append(request)
    return grouped

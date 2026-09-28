"""Micro-compaction: truncate large tool results to save context window space."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

DEFAULT_MAX_RESULT_CHARS = 20_000
TRUNCATION_MARKER = "\n\n[... output truncated ({original} chars → {truncated} chars). Use Read tool for full content if needed.]"
# TRUNCATION_MARKER at the very end of an output, capturing both counts.
_TRUNCATION_MARKER_RE = re.compile(
    re.escape(TRUNCATION_MARKER)
    .replace(re.escape("{original}"), "(?P<original>[0-9]+)")
    .replace(re.escape("{truncated}"), "(?P<truncated>[0-9]+)")
    + r"\Z"
)

# Environment variables controlling micro-compaction.
MAX_CHARS_ENV = "KODER_MICRO_COMPACT_MAX_CHARS"
ENABLED_ENV = "KODER_MICRO_COMPACT"

_FALSEY = {"0", "false", "no", "off"}


def configured_max_result_chars() -> int | None:
    """``KODER_MICRO_COMPACT_MAX_CHARS`` when it holds a positive integer, else None."""
    raw_max = os.environ.get(MAX_CHARS_ENV)
    if raw_max is None or not raw_max.strip():
        return None
    try:
        parsed = int(raw_max.strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def micro_compact_enabled() -> bool:
    """``KODER_MICRO_COMPACT`` is on unless set to ``0``/``false``/``no``/``off``."""
    raw_enabled = os.environ.get(ENABLED_ENV)
    return raw_enabled is None or raw_enabled.strip().lower() not in _FALSEY


@dataclass
class MicroCompactConfig:
    """Configuration for micro-compaction."""

    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    enabled: bool = True

    @classmethod
    def from_env(cls) -> "MicroCompactConfig":
        """Build a config from environment variables.

        - ``KODER_MICRO_COMPACT`` toggles the whole behavior. It defaults to ON;
          set it to ``0``/``false``/``no``/``off`` to disable.
        - ``KODER_MICRO_COMPACT_MAX_CHARS`` overrides the per-output character
          threshold. Invalid or non-positive values fall back to the default.
        """
        return cls(
            max_result_chars=configured_max_result_chars() or DEFAULT_MAX_RESULT_CHARS,
            enabled=micro_compact_enabled(),
        )


def _truncate_text(content: str, max_chars: int) -> str | None:
    """Keep the head of ``content`` and append the truncation marker.

    Returns None when nothing needs cutting. Truncation is idempotent, so every
    write path (including fork/teammate seeds re-writing stored items) persists
    the same bytes: output ending in a marker that matches its retained head is
    left as is while that head fits in ``max_chars``; a longer head is re-cut
    and keeps the originally reported length. Counts are compared and re-emitted
    as strings, since ``int()`` raises on overlong digit runs.
    """
    if len(content) <= max_chars:
        return None
    head, original = content, str(len(content))
    match = _TRUNCATION_MARKER_RE.search(content)
    if match is not None and match["truncated"] == str(match.start()):
        head, original = content[: match.start()], match["original"]
        if len(head) <= max_chars:
            return None
    truncated = head[:max_chars]
    return truncated + TRUNCATION_MARKER.format(original=original, truncated=len(truncated))


def micro_compact_messages(
    messages: list[dict],
    config: MicroCompactConfig | None = None,
    *,
    return_savings: bool = False,
) -> list[dict] | tuple[list[dict], int]:
    """Truncate large tool result messages to save context space.

    Handles two item shapes without ever dropping items or breaking
    tool_call/tool_result pairing:

    1. Chat-completions style: ``role == "tool"`` with a string ``content``.
    2. openai-agents / Responses style: ``type == "function_call_output"`` with
       a string ``output`` field (and a ``call_id`` that is preserved).

    Only oversized single outputs are modified; everything else (roles, ids,
    ordering, item count) is passed through untouched. Truncation keeps the head
    of the content and appends a clear marker. Outputs already carrying that
    marker are recognized, so re-applying this function returns identical items.

    Args:
        messages: Conversation messages / session items.
        config: Optional config overriding defaults.
        return_savings: If True, return (messages, chars_saved) tuple.

    Returns:
        New list of messages with truncated tool results.
        If return_savings=True, returns (messages, total_chars_saved).
    """
    if config is None:
        config = MicroCompactConfig()

    if not config.enabled:
        result = list(messages)
        if return_savings:
            return result, 0
        return result

    max_chars = config.max_result_chars
    result: list[dict] = []
    total_saved = 0

    for msg in messages:
        if not isinstance(msg, dict):
            result.append(msg)
            continue

        # Shape 2: openai-agents function_call_output item with an 'output' field.
        if msg.get("type") == "function_call_output":
            output = msg.get("output")
            new_output = _truncate_text(output, max_chars) if isinstance(output, str) else None
            if new_output is not None:
                result.append({**msg, "output": new_output})
                total_saved += len(output) - len(new_output)
            else:
                result.append(msg)
            continue

        # Shape 1: chat-completions tool role with a string 'content' field.
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            new_content = _truncate_text(content, max_chars) if isinstance(content, str) else None
            if new_content is not None:
                result.append({**msg, "content": new_content})
                total_saved += len(content) - len(new_content)
            else:
                result.append(msg)
            continue

        result.append(msg)

    if return_savings:
        return result, total_saved
    return result

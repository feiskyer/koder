"""Wire messages between the gateway and a session worker.

One JSON object per line, UTF-8, in both directions. Every message has a
``type``. The worker never numbers its events; the gateway assigns ``seq`` when
it records them, so a browser can resume from the last one it applied.

Gateway to worker
    ``submit``        ``{text, images?: [path]}``  a prompt, slash command or ``!`` shell line
    ``interrupt``     ``{send?: bool}``            stop the running turn; ``send`` delivers queued input next
    ``respond``       ``{id, value}``              answer an open input request
    ``cancel_request````{id}``                     dismiss an open input request (a denial)
    ``queue``         ``{op: remove|edit|send, id?, text?}``
    ``rpc``           ``{id, method, params}``     answered by one ``result``
    ``shutdown``      ``{}``

Worker to gateway
    ``ready``      session identity; the worker accepts input from here on
    ``history``    stored conversation as blocks (sent once)
    ``block``      ``{op: put|append|remove|order, ...}``  transcript changes
    ``turn``       ``{op: start|finish, turn, ...}``
    ``mode``       ``{mode, activity?}``           idle | running | awaiting_input | cancelling
    ``request``    ``{op: open|close, ...}``       approvals, questions, form fields, secrets
    ``queue``      ``{entries}``                   input waiting for the running turn
    ``status``     model, usage, context, todos, goal, pull request
    ``commands``   slash commands and agents for completion
    ``notice``     a short transient message
    ``prefill``    text to place in the composer
    ``suggestion`` a suggested next prompt
    ``redirect``   ``{session_id, clear}``         open another session instead
    ``result``     ``{id, ok, value|error}``       the answer to one ``rpc``
    ``exit``       ``{code}``                      last message before the process ends
"""

from __future__ import annotations

import json
from typing import Any

PROTOCOL_VERSION = 1

# Bounds on what one message may carry; larger sources are clipped and marked.
MAX_OUTPUT_CHARS = 64 * 1024
MAX_INPUT_VALUE_CHARS = 16 * 1024
MAX_LINE_BYTES = 32 * 1024 * 1024


def encode(message: dict[str, Any]) -> bytes:
    """One message as a single line; never contains a raw newline."""
    return (
        json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=str).encode(
            "utf-8", "replace"
        )
        + b"\n"
    )


def decode(line: bytes | str) -> dict[str, Any] | None:
    """Parse one line; anything that is not a typed object is dropped."""
    try:
        message = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        return None
    return message


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    """``text`` bounded to ``limit`` characters and whether anything was cut."""
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def clip_inputs(inputs: Any, limit: int = MAX_INPUT_VALUE_CHARS) -> Any:
    """Tool arguments with oversized string values shortened in place of removal."""
    if isinstance(inputs, dict):
        return {str(key): clip_inputs(value, limit) for key, value in inputs.items()}
    if isinstance(inputs, list):
        return [clip_inputs(value, limit) for value in inputs[:200]]
    if isinstance(inputs, str) and len(inputs) > limit:
        return inputs[:limit] + f"\n… [{len(inputs) - limit} more characters]"
    return inputs

"""Stored session items as transcript blocks for the browser.

The same projection serves a worker restoring its session and the gateway
showing a session that has no worker. It reads only what it is given; it never
replays, executes or authorizes anything.

Block shapes (every block has ``id`` and ``kind``):

``user``       ``text``, ``images`` (count), ``steer`` (sent while a turn ran)
``assistant``  ``text``, ``phase``
``reasoning``  ``text``, ``phase``
``tool``       ``name``, ``inputs``, ``output``, ``truncated``, ``status``, ``call_id``,
               ``started`` (epoch seconds, while running), ``duration`` (seconds)
``agents``     ``agents`` (rows), ``result``
``notice``     ``text``, ``level`` (info | success | warning | error)
``output``     ``source`` (command | shell | system), ``text``, ``ansi``
``summary``    ``outcome``, ``elapsed`` and usage figures for one finished turn
"""

from __future__ import annotations

import json
import re
from typing import Any

from koder_agent.core.queued_input import (
    QUEUED_TOOL_OUTPUT_HEADER,
    strip_queued_input_from_tool_output,
)
from koder_agent.core.tool_interruption import is_interrupted_tool_output

from .protocol import clip, clip_inputs

GOAL_MARKER = "[Goal continuation]"
INTERRUPTION_MARKER = "[Synthetic interruption marker]"
_MENTION_HEADS = (
    "<file ",
    "<resource ",
    "<session ",
    "[File not found",
    "[Directory not readable",
    "[MCP server not available",
    "[Error reading",
)
_REQUEST = "\n\nUser request: "
_TRUNCATED = re.compile(r"\.\.\.\[truncated \d+ (?:characters|chars)\]\.\.\.")
_QUEUED_ITEM = re.compile(r"^\d+\. (.*)$")
_IMAGE_PARTS = {"image_url", "input_image"}
_ATTACHMENT_PARTS = {"input_audio", "input_file"}


def message_parts(content: Any) -> tuple[str, int]:
    """Displayable text of a stored message and how many images it carried."""
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list):
        return "", 0
    texts: list[str] = []
    images = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type", "")
        if kind in {"text", "input_text", "output_text"} and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif kind == "refusal" and isinstance(part.get("refusal"), str):
            texts.append(part["refusal"])
        elif kind in _IMAGE_PARTS:
            images += 1
        elif kind in _ATTACHMENT_PARTS:
            texts.append(f"[Stored {kind} attachment]")
    return "\n".join(texts), images


def display_user_text(text: str) -> str:
    """The request as typed: ``@`` mention bodies the runtime prepended are dropped."""
    if _REQUEST in text and text.lstrip().startswith(_MENTION_HEADS):
        return text.rsplit(_REQUEST, 1)[1]
    return text


def queued_inputs(output: str) -> list[str]:
    """Steer messages the runtime attached to a tool result."""
    marker = f"[{QUEUED_TOOL_OUTPUT_HEADER}]"
    if marker not in output:
        return []
    found = []
    for line in output.split(marker, 1)[1].splitlines():
        match = _QUEUED_ITEM.match(line)
        if match:
            found.append(match.group(1))
        elif found and line.strip():
            # A steer message may span lines; they continue its numbered item.
            found[-1] += "\n" + line
    return found


_classifier: Any = None


def output_failed(name: str, output: str) -> bool:
    """Whether a tool result reads as a failure, by the live renderer's own test."""
    global _classifier
    if not output:
        return False
    try:
        if _classifier is None:
            from rich.console import Console

            from koder_agent.core.streaming_display import StreamingDisplayManager

            _classifier = StreamingDisplayManager(Console(quiet=True))
        return bool(_classifier._is_error_output(output, name))
    except Exception:
        return False


def tool_block(
    identity: str,
    *,
    name: str,
    inputs: Any,
    output: str = "",
    status: str,
    call_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    text, clipped = clip(output)
    return {
        "id": identity,
        "kind": "tool",
        "name": name,
        "inputs": clip_inputs(inputs) if inputs else None,
        "output": text,
        "truncated": clipped or bool(_TRUNCATED.search(text)),
        "status": status,
        "call_id": call_id,
        **extra,
    }


def _reasoning_text(item: dict) -> str:
    parts = []
    for key in ("summary", "content"):
        value = item.get(key)
        if isinstance(value, list):
            parts.extend(
                part["text"]
                for part in value
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    return "\n\n".join(part for part in parts if part.strip())


def project_all_blocks(items: list[Any]) -> list[dict[str, Any]]:
    """Project every stored session item into transcript blocks without truncation."""
    blocks: list[dict[str, Any]] = []
    calls: dict[str, int] = {}

    def add(kind: str, **fields: Any) -> None:
        blocks.append({"id": f"h{len(blocks)}", "kind": kind, **fields})

    for item in items:
        if not isinstance(item, dict):
            continue
        kind, role = item.get("type"), item.get("role")
        if kind == "function_call":
            arguments = item.get("arguments") or "{}"
            try:
                inputs = json.loads(arguments) if isinstance(arguments, str) else arguments
            except (TypeError, ValueError):
                inputs = {"arguments": str(arguments)}
            if not isinstance(inputs, dict):
                inputs = {"arguments": inputs}
            call_id = item.get("call_id") if isinstance(item.get("call_id"), str) else None
            if call_id:
                calls[call_id] = len(blocks)
            blocks.append(
                tool_block(
                    f"h{len(blocks)}",
                    name=str(item.get("name") or "tool"),
                    inputs=inputs,
                    status="interrupted",
                    call_id=call_id,
                )
            )
        elif kind == "function_call_output" or role == "tool":
            call_id = item.get("call_id") or item.get("tool_call_id")
            raw = item.get("output", item.get("content", ""))
            stored = raw if isinstance(raw, str) else message_parts(raw)[0]
            output = strip_queued_input_from_tool_output(stored)
            index = calls.pop(call_id, None) if isinstance(call_id, str) else None
            if index is None:
                blocks.append(
                    tool_block(
                        f"h{len(blocks)}",
                        name="",
                        inputs=None,
                        output=output,
                        status="unknown",
                        call_id=call_id if isinstance(call_id, str) else None,
                    )
                )
            else:
                call = blocks[index]
                if is_interrupted_tool_output(stored):
                    status = "interrupted"
                else:
                    status = "failed" if output_failed(call["name"], output) else "completed"
                blocks[index] = tool_block(
                    call["id"],
                    name=call["name"],
                    inputs=call["inputs"],
                    output=output,
                    status=status,
                    call_id=call["call_id"],
                )
            for steer in queued_inputs(stored):
                add("user", text=steer, images=0, steer=True)
        elif kind == "reasoning":
            text = _reasoning_text(item)
            if text:
                add("reasoning", text=text, phase="complete")
        elif role == "user":
            text, images = message_parts(item.get("content"))
            if text.startswith(GOAL_MARKER):
                add("notice", text=GOAL_MARKER, level="info")
            elif text or images:
                add("user", text=display_user_text(text), images=images, steer=False)
        elif role == "assistant":
            text, _ = message_parts(item.get("content"))
            if text.startswith(INTERRUPTION_MARKER):
                add("notice", text="Interrupted before the turn finished", level="warning")
            elif text:
                add("assistant", text=text, phase="complete")

    return blocks


def project_history_page(
    items: list[Any],
    *,
    before: int | None = None,
    limit: int = 120,
    max_chars: int = 2 * 1024 * 1024,
) -> tuple[list[dict[str, Any]], int, int]:
    """Return ``(blocks, remaining_omitted, total)`` ending at index ``before``."""
    blocks = project_all_blocks(items)
    total = len(blocks)
    end = total if before is None else max(0, min(before, total))
    if end <= 0 or limit <= 0:
        return [], end, total
    window_start = max(0, end - limit)
    selected: list[dict[str, Any]] = []
    remaining = max_chars
    for block in reversed(blocks[window_start:end]):
        size = len(block.get("text") or "") + len(block.get("output") or "")
        if selected and size > remaining:
            break
        selected.append(block)
        remaining -= size
    selected.reverse()
    remaining_omitted = end - len(selected)
    return selected, remaining_omitted, total


def project_history(
    items: list[Any], *, max_blocks: int = 400, max_chars: int = 2 * 1024 * 1024
) -> tuple[list[dict[str, Any]], int]:
    """Blocks for the newest part of ``items`` and how many older ones were left out."""
    blocks = project_all_blocks(items)
    selected: list[dict[str, Any]] = []
    remaining = max_chars
    for block in reversed(blocks[-max_blocks:]):
        size = len(block.get("text") or "") + len(block.get("output") or "")
        if size > remaining:
            break
        selected.append(block)
        remaining -= size
    selected.reverse()
    return selected, len(blocks) - len(selected)

"""Read-only, bounded projection of existing Session items for resume details."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from koder_agent.core.tool_interruption import is_interrupted_tool_output

from .adapters import SectionContent
from .contracts import Retention, SectionKind


@dataclass(frozen=True)
class RestoredHistory:
    entries: tuple[SectionContent, ...]
    omitted: int = 0


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type", "")
        if kind in {"text", "input_text", "output_text"} and isinstance(part.get("text"), str):
            parts.append(part["text"])
        elif kind == "refusal" and isinstance(part.get("refusal"), str):
            parts.append(part["refusal"])
        elif kind in {"image_url", "input_image", "input_audio", "input_file"}:
            parts.append(f"[Stored {kind} attachment; binary content not displayed]")
    return "\n".join(parts)


def project_session_history(
    items: list[dict], *, max_entries: int = 200, max_chars: int = 2 * 1024 * 1024
) -> RestoredHistory:
    """Restore only observed messages/results; unmatched calls stay interrupted.

    This function cannot execute, replay or authorize anything. It has no file
    or service access; omitted data remains owned by Session, not this UI cache.
    """
    if max_entries < 1 or max_chars < 1:
        return RestoredHistory((), len(items))
    projected: list[SectionContent] = []
    calls: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        kind, role = item.get("type"), item.get("role")
        if kind == "function_call":
            identity = item.get("call_id")
            arguments = item.get("arguments") or "{}"
            try:
                inputs = json.loads(arguments) if isinstance(arguments, str) else arguments
            except (TypeError, ValueError):
                inputs = {"arguments": str(arguments)}
            if not isinstance(inputs, dict):
                inputs = {"arguments": inputs}
            if isinstance(identity, str) and identity:
                calls[identity] = len(projected)
            projected.append(
                SectionContent(
                    SectionKind.TOOL,
                    "",
                    name=str(item.get("name") or "tool"),
                    source_id=identity if isinstance(identity, str) else None,
                    inputs=inputs,
                    status="interrupted",
                )
            )
        elif kind == "function_call_output" or role == "tool":
            identity = item.get("call_id") or item.get("tool_call_id")
            output = item.get("output", item.get("content", ""))
            text = output if isinstance(output, str) else _message_text(output)
            index = calls.pop(identity, None) if isinstance(identity, str) else None
            if index is None:
                projected.append(
                    SectionContent(SectionKind.TOOL, text, source_id=identity, status="unknown")
                )
            else:
                previous = projected[index]
                projected[index] = SectionContent(
                    SectionKind.TOOL,
                    text,
                    name=previous.name,
                    source_id=previous.source_id,
                    inputs=previous.inputs,
                    # Stored output proves a result, not success of the action;
                    # the synthetic record of a killed/cancelled run proves neither.
                    status=("interrupted" if is_interrupted_tool_output(output) else "completed"),
                )
        elif role in {"user", "assistant"}:
            text = _message_text(item.get("content"))
            if text:
                projected.append(
                    SectionContent(
                        SectionKind.USER if role == "user" else SectionKind.ASSISTANT,
                        text,
                        retention=Retention.UNKNOWN,
                    )
                )

    selected: list[SectionContent] = []
    remaining = max_chars
    for entry in reversed(projected[-max_entries:]):
        size = len(entry.text) + len(json.dumps(entry.inputs, ensure_ascii=False, default=str))
        if size > remaining:
            break
        selected.append(entry)
        remaining -= size
    selected.reverse()
    return RestoredHistory(tuple(selected), len(projected) - len(selected))

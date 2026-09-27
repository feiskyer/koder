"""Pure subagent snapshots: one row per child, details with the final answer.

Compact rows follow §11.3: ``● label · current action · elapsed`` (the dot
color is the child's lifecycle status). Details list each child's status,
tool uses, observed tools and final answer. Ordering is the declared order,
then the agent ID; caller mappings are never mutated.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from rich.text import Text

from ..copy import plural, ui_debug_enabled
from .tools import (
    DETAIL_MAX_BYTES,
    DETAIL_MAX_LINES,
    PREVIEW_MAX_BYTES,
    PREVIEW_MAX_LINES,
    _inline,
    _status,
    _token,
    _View,
    format_elapsed,
    tool_verb,
)

COMPACT_AGENT_ROWS = 4
DETAIL_AGENT_ROWS = 128
_STATUS_ORDER = (
    "running",
    "blocked",
    "awaiting approval",
    "awaiting_approval",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
    "idle",
    "unknown",
)
_ACTIONS = {
    "completed": "Done",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "interrupted": "Interrupted",
    "blocked": "Blocked",
    "awaiting approval": "Waiting for approval",
    "awaiting_approval": "Waiting for approval",
    "idle": "Idle",
    "unknown": "Unknown",
}
_TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def _string(value: object, fallback: str = "") -> str:
    return value if isinstance(value, str) else fallback


def _order(agent: Mapping[str, Any]) -> tuple[bool, int | float, str]:
    order = agent.get("order")
    valid = isinstance(order, (int, float)) and not isinstance(order, bool)
    valid = valid and (not isinstance(order, float) or math.isfinite(order))
    return not valid, order if valid else 0, _string(agent.get("agent_id"))


def _uses(agent: Mapping[str, Any]) -> int | None:
    value = agent.get("tool_uses")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _counts(agents: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    states = Counter(_status(agent.get("status"))[0] for agent in agents)
    ordered = [status for status in _STATUS_ORDER if status in states]
    ordered.extend(sorted(states.keys() - set(ordered)))
    state_text = " · ".join(f"{states[status]} {status}" for status in ordered)
    known = [_uses(agent) for agent in agents]
    total = sum(value for value in known if value is not None)
    unknown = sum(value is None for value in known)
    use_text = (
        f"{total} tool uses" if not unknown else f"{total} known tool uses; {unknown} unknown"
    )
    return f"Agents: {len(agents)} · {use_text}", state_text


def _action(agent: Mapping[str, Any]) -> str:
    status = _status(agent.get("status"))[0]
    if status == "running":
        current = _string(agent.get("current_tool"))
        return tool_verb(current) if current else "Working"
    return _ACTIONS.get(status, status)


def _identity(agent: Mapping[str, Any]) -> str:
    return _string(agent.get("label")) or _string(agent.get("agent_id"), "(unlabelled)")


def _row(agent: Mapping[str, Any], width: int) -> tuple[Text, bool]:
    """``● label · action[ · N tool uses][ · elapsed]`` truncated to ``width``."""
    status, symbol, dot = _status(agent.get("status"))
    parts = [_action(agent)]
    uses = _uses(agent)
    if uses:
        parts.append(plural(uses, "tool use"))
    elapsed = agent.get("elapsed")
    shown = format_elapsed(elapsed, running=status not in _TERMINAL)
    if shown:
        parts.append(shown)
    suffix = " · " + " · ".join(parts)
    suffix, clipped = _inline(suffix, max(1, width * 2 // 3), budget=512)
    lead = f"  {symbol} "
    room = max(0, width - len(lead) - len(suffix))
    label, short = _inline(_identity(agent), room, budget=2048)
    row = Text(no_wrap=True, overflow="ellipsis")
    row.append("  ")
    row.append(symbol, dot)
    row.append(" ")
    row.append(label, "bold")
    row.append(suffix, _token("muted") if status != "failed" else _token("error"))
    if row.cell_len > width:
        row.truncate(max(1, width), overflow="ellipsis")
        clipped = True
    return row, clipped or short


def _detail_rows(view: _View, agent: Mapping[str, Any], width: int, debug: bool) -> None:
    status = _status(agent.get("status"))[0]
    row, _ = _row(agent, width)  # full fields follow below
    view.add_row(row)
    style = _status(agent.get("status"))[2]
    view.add(f"Status: {status}", style, max_bytes=512, max_lines=4, prefix="    ")
    if debug:
        identity = _string(agent.get("agent_id"), "(not supplied)")
        view.add(f"Agent ID: {identity}", max_bytes=1024, max_lines=8, prefix="    ")
    label = _string(agent.get("label"))
    if label and debug:
        view.add(f"Label: {label}", max_bytes=1024, max_lines=8, prefix="    ")
    current = _string(agent.get("current_tool"))
    if current:
        view.add(f"Current tool: {current}", max_bytes=1024, max_lines=8, prefix="    ")
    uses = _uses(agent)
    view.add(f"Tool uses: {uses if uses is not None else '(unknown)'}", max_lines=4, prefix="    ")
    tools = agent.get("tools")
    if isinstance(tools, Sequence) and not isinstance(tools, str) and tools:
        names = ", ".join(str(tool) for tool in tools if isinstance(tool, str))
        if names:
            view.add(f"Tools: {names}", max_bytes=2048, max_lines=8, prefix="    ")
    description = _string(agent.get("detail"))
    if description:
        view.add(f"Detail: {description}", max_bytes=4096, max_lines=32, prefix="    ")
    answer = _string(agent.get("answer"))
    if answer.strip():
        view.add("Answer:", "bold", max_lines=1, prefix="    ")
        view.add(answer.strip("\n"), max_bytes=16 * 1024, max_lines=256, prefix="    ")


def render_agents(
    agents: Sequence[Mapping[str, Any]],
    *,
    width: int = 80,
    detail: bool = False,
    result: str | None = None,
) -> Text:
    """Render a snapshot; input order, mappings and permission state stay intact.

    Compact mode displays at most four child rows plus a hidden-count hint.
    Detail mode admits at most 128 children within 64 KiB / 2,048 physical
    lines and reports hidden children. Missing tool-use counts are not zeroes.
    ``result`` is the parent tool's final output, shown when no per-agent
    answer is available.
    """
    width = max(1, width)
    total = len(agents)
    debug = detail and ui_debug_enabled()
    muted = _token("muted")
    if not total:
        return Text("No agents", muted)
    budget = "Display budget: 64 KiB / 2048 lines / 128 agent rows."
    if detail:
        reserve = f"{total} agents hidden\n… shortened in this view"
        if debug:
            reserve += f"\nLocal display: truncated; caller data unchanged.\n{budget}"
    else:
        reserve = f"… +{total} more agents (ctrl+o)"
    view = _View(
        width,
        max_lines=DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES,
        max_bytes=DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES,
        footer_reserve=reserve,
    )
    ordered = sorted(agents, key=_order)
    if detail:
        heading, counts = _counts(agents)
        view.add(heading, "bold", max_bytes=1024, max_lines=3)
        if counts:
            view.add(counts, muted, max_bytes=2048, max_lines=8)
    displayed = 0
    for agent in ordered[: DETAIL_AGENT_ROWS if detail else COMPACT_AGENT_ROWS]:
        if not view.lines_left or view.bytes_left < 256:
            break
        previous_rows = len(view.rows)
        if detail:
            _detail_rows(view, agent, width, debug)
        else:
            row, clipped = _row(agent, width)
            view.clipped |= clipped
            view.add_row(row)
        if len(view.rows) == previous_rows:
            break
        displayed += 1
    if (
        detail
        and result
        and result.strip()
        and not any(_string(agent.get("answer")).strip() for agent in agents)
    ):
        view.add("Result:", "bold", max_lines=1)
        view.add(result.strip("\n"), max_bytes=16 * 1024, max_lines=256)
    hidden = total - displayed
    footer: list[str] = []
    if hidden:
        footer.append(f"{hidden} agents hidden" if detail else f"… +{hidden} more agents (ctrl+o)")
    if detail:
        if debug:
            note = (
                "Local display: truncated; caller data unchanged."
                if view.clipped or hidden
                else "Local display: not truncated; caller data unchanged."
            )
            footer.extend((note, budget))
        elif view.clipped:
            footer.append("… shortened in this view")
    elif view.clipped and not hidden:
        footer.append("… (ctrl+o)")
    return view.finish("\n".join(footer))

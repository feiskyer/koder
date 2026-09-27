"""Plan (todo) block: ``● Updated plan`` with ☐ / ◐ / ☑ items (§11.2, §11.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rich.text import Text

from .. import theme
from .tools import (
    BRANCH,
    PREVIEW_MAX_BYTES,
    PREVIEW_MAX_LINES,
    _header,
    _View,
)

MARKS = {"completed": "☑", "in_progress": "◐", "pending": "☐"}
_OUTPUT_MARKS = {"✔": "completed", "✅": "completed", "☑": "completed", "◐": "in_progress"}
_OUTPUT_MARKS.update({"□": "pending", "☐": "pending", "⏳": "pending", "🔄": "in_progress"})
_TITLES = {"todo_write": "Updated plan", "todo_read": "Plan"}


def _normal_status(value: object) -> str:
    text = str(value or "pending").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in MARKS else "pending"


def todo_items(inputs: Mapping | None, output: str | None) -> list[tuple[str, str]]:
    """``(status, content)`` from the call's ``todos`` input, else its output."""
    todos = inputs.get("todos") if isinstance(inputs, Mapping) else None
    items: list[tuple[str, str]] = []
    if isinstance(todos, Sequence) and not isinstance(todos, (str, bytes)):
        for todo in todos:
            if not isinstance(todo, Mapping):
                continue
            content = str(todo.get("content") or "").strip()
            if content:
                items.append((_normal_status(todo.get("status")), content))
        if items or todos == []:
            return items
    for raw in (output or "").splitlines():
        line = raw.strip()
        if line.startswith(BRANCH):
            line = line[len(BRANCH) :].strip()
        for mark, status in _OUTPUT_MARKS.items():
            if line.startswith(mark):
                items.append((status, line[len(mark) :].strip()))
                break
    return items


def render_todo(
    name: str,
    *,
    inputs: Mapping | None = None,
    output: str | None = None,
    status: str = "completed",
    width: int = 80,
) -> Text:
    """Render a plan update; completed items are muted, in-progress bold."""
    width = max(1, width)
    view = _View(
        width, max_lines=PREVIEW_MAX_LINES, max_bytes=PREVIEW_MAX_BYTES, footer_reserve="…"
    )
    view.add_row(_header(_TITLES.get(name, "Plan"), "", status, width))
    muted = theme.rich_style("muted")
    items = todo_items(inputs, output)
    if not items:
        if status == "completed":
            cleared = output and "cleared" in output.lower()
            empty = output and "no todos" in output.lower()
            label = "Cleared" if cleared else "Empty" if empty or not output else ""
            if label:
                view.add(label, muted, prefix="  " + BRANCH)
        return view.finish("…" if view.clipped else "")
    for index, (state, content) in enumerate(items):
        style = muted if state == "completed" else "bold" if state == "in_progress" else ""
        prefix = ("  " + BRANCH if index == 0 else "    ") + MARKS[state] + " "
        if not view.add(
            content,
            style,
            prefix=prefix,
            prefix_style=muted if state != "in_progress" else "bold",
            max_lines=2,
        ):
            if not view.lines_left:
                break
    return view.finish("…" if view.clipped else "")

"""Plan block: ``● Updated plan`` with ☐ / ◐ / ☑ (§11.2, §11.3)."""

from __future__ import annotations

import io

import pytest
from rich.cells import cell_len
from rich.console import Console

from koder_agent.ui import theme
from koder_agent.ui.panels.todo import render_todo, todo_items

TODOS = [
    {"content": "Read code", "status": "completed"},
    {"content": "Write tests", "status": "in_progress"},
    {"content": "Ship", "status": "pending"},
]


def _lines(view, width=80) -> list[str]:
    stream = io.StringIO()
    Console(file=stream, width=width, color_system=None).print(view)
    return stream.getvalue().splitlines()


def test_items_prefer_structured_inputs_over_output_text():
    assert todo_items({"todos": TODOS}, "Updated Plan\n  └ □ other") == [
        ("completed", "Read code"),
        ("in_progress", "Write tests"),
        ("pending", "Ship"),
    ]


def test_items_fall_back_to_tool_output_markers():
    output = "Current Plan\n  └ ✔ Done thing\n    □ Next thing"
    assert todo_items(None, output) == [("completed", "Done thing"), ("pending", "Next thing")]


def test_completed_items_are_muted_and_in_progress_bold(monkeypatch):
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    theme.reset_theme()
    view = render_todo("todo_write", inputs={"todos": TODOS})
    console = Console(width=80)
    done = view.plain.index("Read code")
    active = view.plain.index("Write tests")
    assert view.get_style_at_offset(console, done).dim
    assert view.get_style_at_offset(console, active).bold
    assert view.get_style_at_offset(console, 0) == theme.rich_style("success")


def test_cleared_and_read_titles():
    assert _lines(render_todo("todo_write", inputs={"todos": []}, output="Todo list cleared.")) == [
        "● Updated plan",
        "  └ Cleared",
    ]
    assert _lines(render_todo("todo_read", output="No todos found. The list is empty.")) == [
        "● Plan",
        "  └ Empty",
    ]


def test_running_plan_has_muted_dot_and_no_items_yet():
    view = render_todo("todo_write", status="running")
    assert _lines(view) == ["● Updated plan"]
    assert view.get_style_at_offset(Console(width=80), 0) == theme.rich_style("muted")


@pytest.mark.parametrize("width", (1, 5, 20, 60))
def test_long_hostile_items_are_folded_inside_width_and_inert(width):
    todos = [{"content": "界" * 300 + "\x1b[2J", "status": "pending"} for _ in range(100)]
    lines = _lines(render_todo("todo_write", inputs={"todos": todos}, width=width), width)
    assert all(cell_len(line) <= width for line in lines)
    assert not any("\x1b" in line for line in lines)
    assert len(lines) <= 48

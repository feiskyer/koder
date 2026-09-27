"""Snapshot-only agent panel contracts, including physical display budgets."""

from __future__ import annotations

import builtins
import copy
import io
import socket
import subprocess
from pathlib import Path
from types import MappingProxyType

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from koder_agent.ui import theme
from koder_agent.ui.copy import DEBUG_ONLY_TERMS
from koder_agent.ui.panels.agents import render_agents
from koder_agent.ui.panels.tools import (
    DETAIL_MAX_BYTES,
    DETAIL_MAX_LINES,
    PREVIEW_MAX_BYTES,
    PREVIEW_MAX_LINES,
)

WIDTHS = (160, 100, 72, 60)


def _render(view: Text, width: int) -> str:
    stream = io.StringIO()
    Console(file=stream, width=width, color_system=None, force_terminal=False).print(view)
    return stream.getvalue()


def _assert_budget(rendered: str, width: int, *, detail: bool = False) -> None:
    assert len(rendered.encode("utf-8")) <= (DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES)
    assert len(rendered.splitlines()) <= (DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES)
    assert all(cell_len(line) <= width for line in rendered.splitlines())


@pytest.fixture
def debug(monkeypatch):
    """Agent IDs and display diagnostics are only shown with KODER_UI_DEBUG."""
    monkeypatch.setenv("KODER_UI_DEBUG", "1")


def _agents() -> list[dict]:
    statuses = (
        "running",
        "blocked",
        "awaiting approval",
        "completed",
        "failed",
        "cancelled",
        "idle",
        "running",
    )
    return [
        {
            "agent_id": f"id-{index}",
            "label": f"Worker {index}",
            "status": status,
            "current_tool": "read_file" if status == "running" else None,
            "tool_uses": index,
            "detail": f"caller detail {index}",
            "order": index,
        }
        for index, status in enumerate(statuses)
    ]


@pytest.mark.parametrize("width", WIDTHS)
def test_eight_mixed_agents_have_four_rows_and_hidden_count(width):
    agents = _agents()[::-1]
    before = copy.deepcopy(agents)
    rendered = _render(render_agents(agents, width=width), width)
    _assert_budget(rendered, width)
    assert "… +4 more agents (ctrl+o)" in rendered
    assert sum(line.startswith("  ● ") for line in rendered.splitlines()) == 4
    assert rendered.index("Worker 0") < rendered.index("Worker 1") < rendered.index("Worker 2")
    assert "Worker 4" not in rendered
    assert agents == before


@pytest.mark.parametrize("width", WIDTHS)
def test_details_show_all_eight_supplied_rows_and_their_truth(width, debug):
    agents = _agents()
    rendered = _render(render_agents(agents, width=width, detail=True), width)
    _assert_budget(rendered, width, detail=True)
    assert "Agents: 8" in rendered and "28 tool uses" in rendered
    assert "2 running" in rendered
    for status in ("blocked", "awaiting approval", "completed", "failed", "cancelled", "idle"):
        assert f"1 {status}" in rendered.replace("\n", "")
    for agent in agents:
        assert f"Agent ID: {agent['agent_id']}" in rendered
        assert f"Label: {agent['label']}" in rendered
        assert f"Status: {agent['status']}" in rendered
        assert f"Tool uses: {agent['tool_uses']}" in rendered
        assert f"Detail: {agent['detail']}" in rendered
    assert "hidden" not in rendered
    assert "Local display: not truncated" in rendered
    assert "128 agent rows" in rendered


@pytest.mark.parametrize("width", WIDTHS)
def test_default_details_show_labels_but_no_internal_ids_or_budgets(width):
    agents = _agents()
    rendered = _render(render_agents(agents, width=width, detail=True), width)
    for agent in agents:
        assert f"● {agent['label']}" in rendered
        assert f"Agent ID: {agent['agent_id']}" not in rendered
    assert not any(term in rendered.lower() for term in DEBUG_ONLY_TERMS)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(
    "status",
    (
        "blocked",
        "awaiting approval",
        "running",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
        "idle",
        "unknown",
    ),
)
def test_each_lifecycle_status_is_preserved_in_compact_rows(width, status, monkeypatch):
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    theme.reset_theme()
    actions = {
        "blocked": "Blocked",
        "awaiting approval": "Waiting for approval",
        "running": "Working",
        "completed": "Done",
        "failed": "Failed",
        "cancelled": "Cancelled",
        "interrupted": "Interrupted",
        "idle": "Idle",
        "unknown": "Unknown",
    }
    tokens = {"running": "muted", "completed": "success", "failed": "error", "idle": "muted"}
    agent = {"agent_id": "a", "label": "A", "status": status, "tool_uses": 0}
    view = render_agents([agent], width=width)
    rendered = _render(view, width)
    _assert_budget(rendered, width)
    assert rendered.splitlines()[0] == f"  ● A · {actions[status]}"
    dot = view.get_style_at_offset(Console(width=width), 2)
    assert dot == theme.rich_style(
        tokens.get(status, "muted" if status == "unknown" else "warning")
    )
    if status != "completed":
        assert "Done" not in rendered


@pytest.mark.parametrize("width", WIDTHS)
def test_interleaved_updates_do_not_become_guessed_execution_order(width, debug):
    agents = _agents()
    initial = _render(render_agents(agents[::-1], width=width, detail=True), width)
    updated = copy.deepcopy(agents)
    updated[7].update(status="completed", current_tool=None, tool_uses=9)
    updated[0].update(status="blocked", detail="Awaiting parent input")
    updated[3].update(status="running", current_tool="grep_search", tool_uses=4)
    reordered = [updated[index] for index in (7, 3, 0, 5, 2, 6, 1, 4)]
    rendered = _render(render_agents(reordered, width=width, detail=True), width)
    expected = [f"Agent ID: id-{index}" for index in range(8)]
    assert [initial.index(label) for label in expected] == sorted(
        initial.index(label) for label in expected
    )
    assert [rendered.index(label) for label in expected] == sorted(
        rendered.index(label) for label in expected
    )
    assert "Awaiting parent input" in rendered
    assert "Current tool: grep_search" in rendered
    assert "31 tool uses" in rendered
    # Re-rendering an earlier snapshot is not contaminated by a later one.
    assert _render(render_agents(agents[::-1], width=width, detail=True), width) == initial


@pytest.mark.parametrize("width", WIDTHS)
def test_declared_order_then_id_and_missing_order_fallback(width, debug):
    agents = [
        {"agent_id": "fallback-z", "order": None},
        {"agent_id": "tied-z", "order": 1},
        {"agent_id": "first", "order": 0},
        {"agent_id": "fallback-a"},
        {"agent_id": "tied-a", "order": 1},
        {"agent_id": "nan", "order": float("nan")},
        {"agent_id": "string", "order": "0"},
    ]
    rendered = _render(render_agents(agents, width=width, detail=True), width)
    expected = ("first", "tied-a", "tied-z", "fallback-a", "fallback-z", "nan", "string")
    positions = [rendered.index(f"Agent ID: {identity}") for identity in expected]
    assert positions == sorted(positions)
    assert [agent["agent_id"] for agent in agents] == [
        "fallback-z",
        "tied-z",
        "first",
        "fallback-a",
        "tied-a",
        "nan",
        "string",
    ]


@pytest.mark.parametrize("width", WIDTHS)
def test_unknown_counts_and_idle_are_not_claimed_completed_or_zero(width):
    agents = [
        {"agent_id": "a", "status": "idle"},
        {"agent_id": "b", "status": "running", "tool_uses": 3},
        {"agent_id": "c", "status": "blocked", "tool_uses": -1},
        {"agent_id": "d", "tool_uses": True},
    ]
    rendered = _render(render_agents(agents, width=width, detail=True), width)
    assert "3 known tool uses; 3 unknown" in rendered
    assert "Status: idle" in rendered
    assert "Status: unknown" in rendered
    assert "completed" not in rendered
    assert rendered.count("Tool uses: (unknown)") == 3
    assert "Tool uses: 3" in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_huge_cjk_fields_unbroken_text_and_zero_width_flood_are_bounded(width, detail):
    agents = _agents()
    for agent in agents:
        agent["label"] = "界" * 100_000
        agent["current_tool"] = "x" * 100_000
        agent["detail"] = "a" + "\u0301" * 100_000
    before = copy.deepcopy(agents)
    rendered = _render(render_agents(agents, width=width, detail=detail), width)
    _assert_budget(rendered, width, detail=detail)
    if detail:
        assert "Agents: 8" in rendered
        assert "shortened in this view" in rendered
    else:
        assert "(ctrl+o)" in rendered
    assert agents == before


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_hostile_agent_fields_never_become_markup_or_controls(width, detail):
    hostile = "[red]A[/red]\x1b[2J\x1b]8;;evil\x07X\x1b]8;;\x1b\\\r\x9b\u202e"
    agent = {
        "agent_id": hostile,
        "label": hostile,
        "status": "blocked",
        "current_tool": None,
        "tool_uses": 1,
        "detail": hostile,
    }
    view = render_agents([agent], width=width, detail=detail)
    rendered = _render(view, width)
    _assert_budget(rendered, width, detail=detail)
    assert "[red]A[/red]" in rendered
    assert "\x1b" not in rendered and "\x9b" not in rendered
    assert "\r" not in rendered and "\u202e" not in rendered
    segments = list(Console(file=io.StringIO(), width=width).render(view))
    assert not any(segment.control for segment in segments)
    assert not any(segment.style and segment.style.link for segment in segments)


@pytest.mark.parametrize("width", WIDTHS)
def test_detail_row_cap_reports_exact_hidden_count(width, debug):
    agents = [
        {
            "agent_id": f"{index:03}",
            "label": f"Worker {index}",
            "status": "idle",
            "order": index,
            "tool_uses": 0,
        }
        for index in range(150)
    ]
    rendered = _render(render_agents(agents, width=width, detail=True), width)
    _assert_budget(rendered, width, detail=True)
    assert rendered.count("Agent ID:") == 128
    assert "22 agents hidden" in rendered
    assert "150 idle" in rendered
    assert "Local display: truncated" in rendered
    assert "Agent ID: 127" in rendered
    assert "Agent ID: 128" not in rendered


@pytest.mark.parametrize("width", WIDTHS)
def test_empty_snapshot_and_immutable_mappings(width):
    rendered = _render(render_agents([], width=width), width)
    assert rendered == "No agents\n"
    agents = (MappingProxyType({"agent_id": "a", "status": "idle", "tool_uses": 0}),)
    rendered = _render(render_agents(agents, width=width), width)
    assert "  ● a · Idle" in rendered


def test_no_io_or_permission_state_mutation(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Pure agent content must not perform I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Console, "__init__", forbidden)
    agents = _agents()
    agents[2]["permission"] = {"approved": False, "pending": ["write_file"]}
    before = copy.deepcopy(agents)
    for detail in (False, True):
        assert isinstance(render_agents(agents, detail=detail), Text)
    assert agents == before
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("width", (1, 2, 5, 10, 4096))
@pytest.mark.parametrize("detail", (False, True))
def test_extreme_viewports_still_honor_total_budget(width, detail):
    rendered = _render(render_agents(_agents(), width=width, detail=detail), width)
    _assert_budget(rendered, width, detail=detail)


@pytest.mark.parametrize("width", WIDTHS)
def test_byte_cap_hidden_count_matches_rows_actually_present(width):
    agents = [
        {
            "agent_id": f"{index:03}",
            "label": f"{index}a" + "\u0301" * 2_000,
            "status": "running",
            "current_tool": "t" + "\u0301" * 2_000,
            "tool_uses": 0,
            "order": index,
        }
        for index in range(8)
    ]
    rendered = _render(render_agents(agents, width=width), width)
    _assert_budget(rendered, width)
    shown = sum(line.startswith("  ● ") for line in rendered.splitlines())
    assert f"+{8 - shown} more agents" in rendered


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("detail", (False, True))
def test_styled_agent_rows_also_fit_bytes_and_physical_lines(width, detail):
    agents = _agents() * 20
    agents = [
        dict(agent, agent_id=str(index), label="界" * 500, detail="D" * 5000, order=index)
        for index, agent in enumerate(agents)
    ]
    view = render_agents(agents, width=width, detail=detail)
    stream = io.StringIO()
    console = Console(
        file=stream, width=width, height=25, color_system="standard", force_terminal=True
    )
    assert console.width == width
    console.print(view)
    rendered = stream.getvalue()
    assert len(rendered.encode("utf-8")) <= (DETAIL_MAX_BYTES if detail else PREVIEW_MAX_BYTES)
    assert len(rendered.splitlines()) <= (DETAIL_MAX_LINES if detail else PREVIEW_MAX_LINES)
    assert ("hidden" if detail else "more agents") in rendered

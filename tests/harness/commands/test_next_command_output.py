"""Slash output under the next renderer: semantic blocks, no markup leaks (WP3)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import koder_agent.harness.commands.interactive as interactive
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.next_view import (
    HIDDEN_MENU_COMMANDS,
    MENU_PRIORITY,
    order_menu_commands,
)
from koder_agent.ui.segments import fragments_text, render_to_fragments


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def printed(monkeypatch):
    """Next renderer active: capture renderables printed through the host route."""
    captured = []
    monkeypatch.setattr(interactive, "next_output_active", lambda: True)
    monkeypatch.setattr(
        interactive, "print_reflowable", lambda _console, renderable: captured.append(renderable)
    )
    return captured


def _text(renderable, width=100):
    return fragments_text(render_to_fragments(renderable, width=width))


def _run(handler, command, scheduler=None):
    return asyncio.run(handler.handle_slash_input(command, scheduler=scheduler))


def test_help_in_next_prints_clean_view_with_next_keybindings(printed):
    handler = HarnessInteractiveCommandHandler()
    assert _run(handler, "/help") == ""
    assert len(printed) == 1
    text = _text(printed[0])
    assert "ctrl+o" in text and "alt+↑" in text and "esc" in text
    assert "/help" in text
    assert "[bold" not in text and "[dim" not in text
    assert "Harness" not in text and "╭" not in text


def test_help_for_one_command_is_unchanged_in_next(printed):
    handler = HarnessInteractiveCommandHandler()
    assert (
        _run(handler, "/help hooks") == "/hooks: List and manage trust approvals for runtime hooks"
    )
    assert printed == []


def test_help_without_a_mounted_host_prints_the_plain_console_panel(monkeypatch):
    """Headless ``koder -p "/help"`` (text output) has no mounted host."""
    captured = []
    monkeypatch.setattr(interactive, "next_output_active", lambda: False)
    monkeypatch.setattr(interactive, "print_reflowable", lambda _c, r: captured.append(r))
    handler = HarnessInteractiveCommandHandler()
    assert _run(handler, "/help") == ""
    assert type(captured[0]).__name__ == "Panel"
    assert "Command Catalog" in captured[0].renderable and "/help" in captured[0].renderable


def test_status_in_next_is_an_aligned_card(printed):
    handler = HarnessInteractiveCommandHandler()
    scheduler = SimpleNamespace(session=SimpleNamespace(session_id="2026-09-24T01:02:03.004"))
    assert _run(handler, "/status", scheduler) == ""
    text = _text(printed[0])
    lines = text.splitlines()
    assert lines[0] == "Status"
    keys = ("Version", "Model", "Session", "Directory", "Permission")
    rows = {line.split()[0]: line for line in lines[1:] if line.strip()}
    assert set(keys) <= set(rows)
    columns = {rows[key].index(rows[key].split()[1]) for key in keys}
    assert len(columns) == 1  # values share one column
    assert "2026-09-24T01:02:03.004" in rows["Session"]
    assert "local-runtime" not in text and "connectivity" not in text


def test_status_outside_next_keeps_legacy_text(monkeypatch):
    monkeypatch.setattr(interactive, "next_output_active", lambda: False)
    handler = HarnessInteractiveCommandHandler()
    output = _run(handler, "/status")
    assert "Runtime slash commands:" in output and "connectivity: local" in output


def test_status_without_console_returns_text_even_in_next(printed):
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = _run(handler, "/status")
    assert "Runtime slash commands:" in output
    assert printed == []


def test_menu_command_list_is_curated_and_hides_internal_commands():
    handler = HarnessInteractiveCommandHandler()
    menu = [name for name, _ in order_menu_commands(handler.get_command_list())]
    everything = {name for name, _ in handler.get_command_list()}
    assert not set(menu) & HIDDEN_MENU_COMMANDS
    assert set(menu) == everything - HIDDEN_MENU_COMMANDS
    present = [name for name in MENU_PRIORITY if name in everything]
    assert menu[: len(present)] == present
    rest = menu[len(present) :]
    assert rest == sorted(rest)


def test_hidden_commands_still_execute():
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = _run(handler, "/summary")
    assert not output.startswith("❌ Unknown command")


def test_mcp_lists_where_stdio_server_logs_go(tmp_path, monkeypatch):
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType

    async def servers(self, cwd=None):
        return [
            MCPServerConfig(name="noisy", transport_type=MCPServerType.STDIO, command="npx"),
        ]

    monkeypatch.setattr(interactive.MCPServerManager, "list_servers", servers)
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    assert "Logs:" not in _run(handler, "/mcp")  # nothing logged yet
    (tmp_path / ".koder" / "logs" / "mcp").mkdir(parents=True)
    output = _run(handler, "/mcp")
    assert "- noisy [" in output
    assert "Logs: " in output and str(tmp_path / ".koder" / "logs" / "mcp") in output

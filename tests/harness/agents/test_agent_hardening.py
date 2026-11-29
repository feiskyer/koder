"""Regression tests for built-in agents, precedence, Windows tools, and hook isolation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from koder_agent.agentic.agent import _get_agents_metadata
from koder_agent.harness.agents.definitions import (
    BUILTIN_AGENT_DEFINITIONS,
    AgentDefinition,
    filter_tools_for_agent_definition,
    get_agent_definitions,
    get_denied_agent_names,
    parse_agent_markdown_file,
)
from koder_agent.harness.agents.runtime_context import cli_agents_scope
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.tools import get_all_tools


def test_verification_agent_has_tight_non_mutating_tool_surface():
    verifier = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "verification")
    names = {tool.name for tool in filter_tools_for_agent_definition(verifier, get_all_tools())}

    assert {"read_file", "glob_search", "grep_search", "run_shell", "git_command"} <= names
    for forbidden in (
        "write_file",
        "edit_file",
        "append_file",
        "notebook_edit",
        "config_tool",
        "cron_create",
        "team_create",
        "enter_worktree",
        "create_goal",
        "agent_tool",
        "task_delegate",
    ):
        assert forbidden not in names, forbidden


def test_explore_agent_omits_skill_tool():
    explore = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "Explore")
    names = {tool.name for tool in filter_tools_for_agent_definition(explore, get_all_tools())}
    assert "get_skill" not in names


def test_bash_tool_group_includes_run_powershell():
    definition = AgentDefinition(
        agent_type="no-shell",
        when_to_use="test",
        system_prompt="test",
        source="projectSettings",
        disallowed_tools=["Bash"],
    )
    fake_tools = [
        SimpleNamespace(name="read_file"),
        SimpleNamespace(name="run_shell"),
        SimpleNamespace(name="run_powershell"),
        SimpleNamespace(name="git_command"),
    ]
    filtered = [tool.name for tool in filter_tools_for_agent_definition(definition, fake_tools)]
    assert filtered == ["read_file"]


def test_allowed_agent_types_accumulates_multiple_entries_and_handles_wildcard(tmp_path):
    multi = tmp_path / "multi.md"
    multi.write_text(
        "---\nname: multi\ndescription: d\ntools: [Agent(Explore), Agent(verification)]\n---\nHi\n",
        encoding="utf-8",
    )
    parsed_multi = parse_agent_markdown_file(
        multi, source="projectSettings", base_dir=str(tmp_path)
    )
    assert parsed_multi.allowed_agent_types == ["Explore", "verification"]

    star = tmp_path / "star.md"
    star.write_text("---\nname: star\ndescription: d\ntools: ['*']\n---\nHi\n", encoding="utf-8")
    parsed_star = parse_agent_markdown_file(star, source="projectSettings", base_dir=str(tmp_path))
    assert parsed_star.allowed_agent_types == []

    empty_parens = tmp_path / "empty.md"
    empty_parens.write_text(
        "---\nname: empty\ndescription: d\ntools: [Agent()]\n---\nHi\n", encoding="utf-8"
    )
    parsed_empty = parse_agent_markdown_file(
        empty_parens, source="projectSettings", base_dir=str(tmp_path)
    )
    assert parsed_empty.allowed_agent_types is None


def test_nested_project_agent_directory_beats_repo_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    root_agents = repo / ".koder" / "agents"
    root_agents.mkdir(parents=True)
    (root_agents / "helper.md").write_text(
        "---\nname: helper\ndescription: root\n---\nRoot prompt.\n", encoding="utf-8"
    )
    sub = repo / "packages" / "sub"
    sub_agents = sub / ".koder" / "agents"
    sub_agents.mkdir(parents=True)
    (sub_agents / "helper.md").write_text(
        "---\nname: helper\ndescription: sub\n---\nSub prompt.\n", encoding="utf-8"
    )

    defs = get_agent_definitions(cwd=sub)
    active = {agent.agent_type: agent for agent in defs.active_agents}
    assert active["helper"].when_to_use == "sub"
    assert active["helper"].system_prompt == "Sub prompt."


def test_denied_agent_names_respects_local_and_user_settings(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".koder").mkdir(parents=True)
    (home / ".koder" / "settings.json").write_text(
        '{"permissions": {"deny": ["Agent(Explore)"]}}', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".koder").mkdir(parents=True)
    (repo / ".koder" / "settings.json").write_text("{}", encoding="utf-8")
    (repo / ".koder" / "settings.local.json").write_text(
        '{"permissions": {"deny": ["Agent(verification)"]}}', encoding="utf-8"
    )

    denied = get_denied_agent_names(repo)
    assert {"Explore", "verification"} <= denied


def test_cli_agents_json_visible_in_agents_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    cli_defs = {"custom-cli-agent": {"description": "CLI defined helper", "prompt": "Help."}}
    with cli_agents_scope(cli_defs):
        metadata = _get_agents_metadata()
    assert "custom-cli-agent: CLI defined helper" in metadata


def test_fork_allowed_when_active_main_agent_is_general_purpose(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    gp = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "general-purpose")
    handler = HarnessInteractiveCommandHandler(emit_console=False)

    launched = {}

    async def fake_launch(**kwargs):
        launched.update(kwargs)
        return SimpleNamespace(
            id="agent-1",
            session_id="sess-1",
            output_path="/tmp/out.txt",
            permission_mode="default",
            model_config=None,
        )

    monkeypatch.setattr(handler.agent_service, "launch_background", fake_launch)
    scheduler = SimpleNamespace(agent_definition=gp, session=SimpleNamespace())

    result = asyncio.run(handler.handle_slash_input("/fork inspect tests", scheduler))
    assert "fork: launched background subagent" in result
    assert launched["prompt"] == "inspect tests"

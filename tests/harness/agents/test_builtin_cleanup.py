"""Retired profiles keep narrow compatibility, not extra execution authority."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from koder_agent.harness.agents.definitions import (
    BUILTIN_AGENT_DEFINITIONS,
    AgentDefinition,
    filter_tools_for_agent_definition,
    get_agent_definitions,
    render_agent_profiles,
    resolve_agent_definition,
)
from koder_agent.harness.agents.service import (
    AgentService,
    agent_definition_matches_record,
    agent_definition_provenance,
)
from koder_agent.harness.permissions.modes import FILE_WRITE_TOOLS, READ_ONLY_TOOLS
from koder_agent.tools import get_all_tools

EXPLORE = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "Explore")


@pytest.mark.parametrize("allow", [None, [], ["*"], ["Read", "Write", "Edit", "AgentTool"]])
@pytest.mark.parametrize("memory", [None, "project"])
def test_denials_apply_without_allowlist_and_after_memory_tools(allow, memory):
    definition = AgentDefinition(
        agent_type="reader",
        when_to_use="test",
        system_prompt="test",
        source="projectSettings",
        tools=allow,
        disallowed_tools=["Write", "Edit", "NotebookEdit", "AgentTool", "Task", "ExitPlanMode"],
        memory=memory,
    )
    tools = [
        SimpleNamespace(name=name)
        for name in [
            "read_file",
            "write_file",
            "append_file",
            "edit_file",
            "notebook_edit",
            "agent_tool",
            "task_delegate",
            "exit_plan_mode",
        ]
    ]
    filtered = filter_tools_for_agent_definition(definition, iter(tools))
    assert [tool.name for tool in filtered] == ["read_file"]


def test_builtin_explorer_has_only_read_tools_and_verifier_can_run_tests():
    tools = get_all_tools()
    explore_names = {tool.name for tool in filter_tools_for_agent_definition(EXPLORE, tools)}
    assert {"read_file", "list_directory", "glob_search", "grep_search"} <= explore_names
    assert explore_names <= READ_ONLY_TOOLS
    verifier = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "verification")
    verifier_names = {tool.name for tool in filter_tools_for_agent_definition(verifier, tools)}
    assert "run_shell" in verifier_names
    assert not verifier_names & FILE_WRITE_TOOLS


def test_plan_is_hidden_alias_and_custom_names_keep_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    definitions = get_agent_definitions(cwd=tmp_path)
    assert resolve_agent_definition("Plan", definitions) == EXPLORE
    assert "- Plan" not in render_agent_profiles(definitions.active_agents)
    assert resolve_agent_definition("statusline-setup", definitions) is None

    directory = tmp_path / ".koder" / "agents"
    directory.mkdir(parents=True)
    for name in ["Plan", "statusline-setup"]:
        path = directory / f"{name}.md"
        text = f"---\nname: {name}\ndescription: Custom definition\n---\nHuman-owned instructions."
        path.write_text(text)
        definition = resolve_agent_definition(name, get_agent_definitions(cwd=tmp_path))
        assert definition.source == "projectSettings"
        assert definition.system_prompt == "Human-owned instructions."
        assert path.read_text() == text


@pytest.mark.parametrize("denied", ["Plan", "Explore"])
def test_plan_alias_does_not_bypass_denials(tmp_path, monkeypatch, denied):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / ".koder"
    directory.mkdir()
    (directory / "settings.json").write_text('{"permissions":{"deny":["Agent(' + denied + ')"]}}')
    assert resolve_agent_definition("Plan", get_agent_definitions(cwd=tmp_path)) is None


def test_plan_alias_does_not_select_a_writable_custom_explorer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / ".koder" / "agents"
    directory.mkdir(parents=True)
    (directory / "Explore.md").write_text(
        "---\nname: Explore\ndescription: Custom writer\ntools: Write\n---\nCustom instructions."
    )
    definitions = get_agent_definitions(cwd=tmp_path)
    assert resolve_agent_definition("Plan", definitions) is None
    assert resolve_agent_definition("Explore", definitions).source == "projectSettings"


def _legacy_definition(name):
    planning = name == "Plan"
    return AgentDefinition(
        agent_type=name,
        when_to_use=(
            "Software architect agent for designing implementation plans."
            if planning
            else "Fast agent specialized for exploring codebases. Use this when you need to "
            "quickly find files, search code, or answer codebase questions."
        ),
        system_prompt=(
            "You are a software architect and planning specialist for Koder. "
            "This is a read-only planning task for exploring the codebase and designing implementation plans."
            if planning
            else "You are a file search specialist for Koder. This is a read-only exploration "
            "task for searching and analyzing existing code."
        ),
        source="built-in",
        base_dir="built-in",
        disallowed_tools=["AgentTool", "ExitPlanMode", "Edit", "Write"],
        model="inherit",
    )


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("Plan", "f8388f0274bb8fc2f75658df075c76eec1d1cb988a642c7d3f7b2f8df799e3c3"),
        ("Explore", "502871304adc66d3491898fbbfed345dfcd41443d34227289c87dc4b7baedafd"),
    ],
)
def test_legacy_migration_matches_verified_baseline_hashes(name, digest):
    assert agent_definition_provenance(_legacy_definition(name))["sha256"] == digest


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Plan", "Explore"])
@pytest.mark.parametrize("model", ["inherit", "synthetic-override"])
async def test_known_legacy_background_record_resumes_with_stricter_profile(
    tmp_path, monkeypatch, name, model
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "koder_agent.harness.agents.service._redacted_model_config_snapshot",
        lambda definition: {"model_override": definition.model},
    )
    old = replace(_legacy_definition(name), model=model)
    current = replace(EXPLORE, model=model)
    seen = []

    async def execute(**kwargs):
        seen.append((kwargs["session_id"], kwargs["agent_definition"]))
        return "verified"

    service = AgentService.for_test(tmp_path)
    try:
        record = await service.launch_background(
            agent_definition=old,
            prompt="old task",
            description="old task",
            cwd=tmp_path,
            permission_mode="bypass",
            executor=execute,
        )
        await service.wait(record.id)
    finally:
        await service.aclose()

    recovered = AgentService.for_test(tmp_path)
    try:
        persisted = recovered.get(record.id)
        assert persisted.profile == name
        assert agent_definition_matches_record(persisted, current)
        assert not agent_definition_matches_record(
            persisted, replace(current, source="projectSettings")
        )
        assert not agent_definition_matches_record(persisted, replace(current, tools=["*"]))
        tampered = replace(
            persisted, definition_provenance={**persisted.definition_provenance, "sha256": "bad"}
        )
        assert not agent_definition_matches_record(tampered, current)
        resumed = await recovered.resume_background(
            agent_id=record.id, agent_definition=current, prompt="continue", executor=execute
        )
        await recovered.wait(resumed.id)
        assert resumed.profile == "Explore"
        assert resumed.definition_provenance == agent_definition_provenance(current)
        assert seen == [(record.session_id, old), (record.session_id, current)]
        assert recovered.get(record.id).state == "completed"
    finally:
        await recovered.aclose()
